"""
S-conjugacy pipeline in a kayviz panel — the GUI version of
notebooks/sconjugacy.ipynb (logic in moebius/sconjugacy.py).

Panel sections, in pipeline order:

  Surface       Prev / Next through data/bsplines/*.json (or pick one),
                flip normals, swap u/v
  Sampling      u range, v range, u and v samples (live)
  Spheres r     lambda: r = lambda / H, the initial sphere congruence; the
                centre surface S + r n is shown (live)
  Directions    t1 at angle theta to the principal direction e1 — constant,
                linearU or linearV (theta start/end) — and its S-conjugate t2,
                shown as a cross field (live)
  Remesh        gradient (slider, -5 / +5 buttons), constraints in [0, 1];
                "Remesh" exports the frame field and runs quadRemesher -> Q
  Projection    "Project onto the surface": glide + fairness over the
                B-spline (Q -> Q'), then every vertex onto its closest point
  Sphere mesh   "Initialise and optimise": spheres from the congruence at the
                face barycentres, then the post-optimisation (quad mesh fixed
                by default: only the spheres approximate the face vertices);
                the initial and the optimised sphere mesh are shown together
  Save          save_sconj_results (OBJ files and state)

Changing the surface, the sampling, lambda or the directions discards the
quad mesh and the spheres (they depend on them).

    python scripts/sconjugacy_gui.py [--surface NAME]
"""

import argparse
import contextlib
import threading
import io
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for sub in ("hanan/src", "kayviz/src"):
    sys.path.insert(0, str(ROOT / "Chakana_Geo" / sub))

import kayviz as kv  # noqa: E402
from hanan.geometry.construction import merge_curves  # noqa: E402

from moebius.pipeline import SCRIPTS_OUT_DIR  # noqa: E402
import moebius.sconjugacy as sc  # noqa: E402
from moebius.glyphs import panels_from_spheres  # noqa: E402
from moebius.pipeline import check_remesher, fair_remeshed_surface  # noqa: E402
from moebius.utils.bsplines import bspline_curvatures, sample_bspline_surface  # noqa: E402
from moebius.utils.spheres import (  # noqa: E402
    center_radius_from_implicit, implicit_sphere_from_center_radius,
)

EXPERIMENT = "experiment0"
OUT_DIR = SCRIPTS_OUT_DIR / "sconjugacy"     # output/scripts/sconjugacy/<surface>/<experiment>/
METHODS = ["constant", "linearU", "linearV"]
PANEL_METHODS = ["centres", "circles", "corners"]     # bisector needs planar faces

# notebook parameters
FIELD = dict(one_frame_per_quad=True, filter_outliers=True,
             max_neighbour_deg=35.0, min_frame_angle_deg=5.0)
EXTRACTOR = "qex"
FAIR = dict(max_iter=20, w_prox=5.0, w_glide=5.0, w_fair=1e-2, w_edge=1e-1, fix_boundary=True)
POSTOPT = dict(w_sphere=2.0, w_unit=10.0, w_fair=0.0, w_prox=1e-5, w_glide=1e-5,
               w_prox_c=0.0, w_reg_v=0.0, w_reg_s=0.0, warmup_iters=10, fix_boundary=True)


def keep_largest_piece(st) -> int:
    """Keep the largest edge-connected piece of Q; return the faces dropped.

    The remesher can leave a stray face joined to the rest only at a vertex.
    hanan's Mesh.orient_faces (used by the fairing) loops forever on a mesh
    with more than one edge-connected piece, so such faces are removed.
    """
    F = [list(f) for f in st.F_remesh]
    par = list(range(len(F)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    owner = {}
    for i, f in enumerate(F):
        for k in range(len(f)):
            e = tuple(sorted((f[k], f[(k + 1) % len(f)])))
            if e in owner:
                par[find(i)] = find(owner[e])
            else:
                owner[e] = i
    roots = np.array([find(i) for i in range(len(F))])
    vals, counts = np.unique(roots, return_counts=True)
    if len(vals) == 1:
        return 0
    keep = np.flatnonzero(roots == vals[np.argmax(counts)])
    used = sorted({v for i in keep for v in F[i]})
    new = {v: k for k, v in enumerate(used)}
    st.V_remesh = st.V_remesh[used]
    st.F_remesh = [[new[v] for v in F[i]] for i in keep]
    st.F_remesh_quads = (np.array(st.F_remesh, dtype=np.int32)
                         if all(len(f) == 4 for f in st.F_remesh) else None)
    return len(F) - len(keep)


def surfaces():
    return sorted(p.stem for p in Path(sc.BSPLINE_DIR).glob("*.json"))


class SConjGUI:

    def __init__(self, surface=None):
        self.names = surfaces()
        if not self.names:
            raise SystemExit(f"no B-spline in {sc.BSPLINE_DIR}")
        start = surface if surface in self.names else self.names[0]
        self.s = {
            "surface": start,
            "u0": 0.1, "u1": 0.9, "v0": 0.1, "v1": 0.9, "nu": 30, "nv": 30,
            "lam": 0.8,
            "method": "constant", "theta": 15.0, "theta0": 0.0, "theta1": 60.0,
            "gradient": 40.0, "constraints": 0.1,
            "fix_mesh": True, "iters": 50, "panel_method": "centres",
            "side_by_side": True, "show_cross": True, "show_centre_surface": True,
        }
        self.init_spheres = None           # (A, B, C) before the post-optimisation
        self.refit = False                 # frame the camera on the next render
        self.load()

    # ── pipeline ─────────────────────────────────────────────────────────────

    def load(self):
        s = self.s
        self.st = sc.load_sconj_surface(s["surface"], EXPERIMENT, out_dir=OUT_DIR,
                                        u_sample_num=int(s["nu"]), v_sample_num=int(s["nv"]),
                                        interval_u=[s["u0"], s["u1"]],
                                        interval_v=[s["v0"], s["v1"]])
        print(f"\n[sconj] {s['surface']}", flush=True)
        self.update_congruence()

    def update_sampling(self):
        s = self.s
        sc.sample_selection(self.st, interval_u=[s["u0"], s["u1"]],
                            interval_v=[s["v0"], s["v1"]],
                            u_sample_num=int(s["nu"]), v_sample_num=int(s["nv"]))
        self.update_congruence()

    def update_congruence(self):
        """Radius lambda / H and the directions; drops Q and the spheres."""
        s, st = self.s, self.st
        st.V_remesh = st.F_remesh = st.F_remesh_quads = None
        st.c_face = st.r_face = None
        st.postopt = None
        self.init_spheres = None
        _, H, _ = bspline_curvatures(st.bspline, st.u_pts, st.v_pts)
        msg = f"H in [{H.min():.3f}, {H.max():.3f}]"
        if (H > 0).any() and (H < 0).any():
            msg += "  WARNING: H changes sign, r = lambda/H blows up"
        with contextlib.redirect_stdout(io.StringIO()):
            sc.compute_radius(st, lam=float(s["lam"]))
            sc.compute_directions(st, method=s["method"], theta_deg=float(s["theta"]),
                                  theta_range=(float(s["theta0"]), float(s["theta1"])))
        r = st.r_H
        print(f"[sconj] {st.u_sample_num}x{st.v_sample_num} samples, {msg}; lambda "
              f"{st.lam:.2f}: r in [{r.min():.4f}, {r.max():.4f}]; directions "
              f"{st.theta_method}", flush=True)

    def remesh(self):
        st = self.st
        sc.export_sconjugate_field(st, **FIELD)
        check_remesher(st.remesher_bin or None)
        res = sc.remesh(st, gradient=float(self.s["gradient"]),
                        constraints=float(self.s["constraints"]), extractor=EXTRACTOR,
                        batch=True)
        st.c_face = st.r_face = None
        st.postopt = None
        self.init_spheres = None
        if st.V_remesh is None:
            print(f"[sconj] remeshing failed (return code {res.get('returncode')})", flush=True)
        else:
            dropped = keep_largest_piece(st)
            if dropped:
                print(f"[sconj] dropped {dropped} face(s) not edge-connected to the rest of Q",
                      flush=True)
            print(f"[sconj] Q: {len(st.V_remesh)} vertices, {len(st.F_remesh)} faces"
                  + ("" if st.F_remesh_quads is not None else " — not all quads"), flush=True)

    def project(self):
        st = self.st
        if st.V_remesh is None:
            print("[sconj] remesh first", flush=True)
            return
        V_raw = st.V_remesh.copy()
        fair_remeshed_surface(st, **FAIR)
        sc.project_mesh_onto_bspline(st)
        st.c_face = st.r_face = None
        st.postopt = None
        self.init_spheres = None
        print(f"[sconj] Q -> Q': moved median "
              f"{np.median(np.linalg.norm(st.V_remesh - V_raw, axis=1)):.2e}", flush=True)

    def spheres(self):
        st = self.st
        if st.vertex_uv is None or st.V_remesh is None:
            print("[sconj] project Q onto the surface first", flush=True)
            return
        if st.F_remesh_quads is None:
            print("[sconj] the sphere mesh needs an all-quad Q", flush=True)
            return
        sc.init_sphere_mesh(st)
        self.init_spheres = implicit_sphere_from_center_radius(st.c_face, st.r_face)
        err0 = sc.sphere_fit_error(st, V=st.V_remesh, A=self.init_spheres[0],
                                   B=self.init_spheres[1], C=self.init_spheres[2])
        sc.setup_sconj_postopt(st, fix_mesh=bool(self.s["fix_mesh"]), **POSTOPT)
        sc.run_sconj_postopt(st, max_iter=int(self.s["iters"]))
        err = sc.sphere_fit_error(st)
        print(f"[sconj] |dist - r|: initial median {np.median(err0):.2e} max {err0.max():.2e}"
              f" -> optimised median {np.median(err):.2e} max {err.max():.2e}", flush=True)

    # ── drawing ──────────────────────────────────────────────────────────────

    def draw_sphere_mesh(self, name, V, A, B, C, shift, color):
        st = self.st
        B = np.asarray(B, float).reshape(-1, 3)
        Vs = V + shift
        # translated spheres: centre c + shift
        A2, B2, C2 = A, B + 2.0 * A[:, None] * shift, C + B @ shift + A * (shift @ shift)
        c, _, plane = center_radius_from_implicit(A2, B2, C2)
        kv.register_surface_mesh(f"{name}: centres (dual mesh)", c, st.sphere_dual_faces,
                                 color=(0.6, 0.02, 0.8), show_edges=True, opacity=0.6)
        pV, pF, curves = panels_from_spheres(Vs, st.F_remesh_quads, A2, B2, C2,
                                             method=self.s["panel_method"],
                                             target_triangles=60, return_boundaries=True)
        kv.register_surface_mesh(f"{name}: panels", pV, pF, color=color)
        kv.register_curve_network(f"{name}: panel boundaries", *merge_curves(curves),
                                  color=(0.1, 0.1, 0.1), radius=0)

    def render(self):
        st, s = self.st, self.s
        kv.clear()
        V, F = sample_bspline_surface(st.bspline, st.u_pts, st.v_pts)
        K, H, _ = bspline_curvatures(st.bspline, st.u_pts, st.v_pts)
        kv.register_surface_mesh("surface", V, F, color=(0.7, 0.7, 0.7), show_edges=True)
        kv.add_scalar_quantity("surface", "H", H.ravel(), defined_on="vertices", show=False)
        kv.add_scalar_quantity("surface", "K", K.ravel(), defined_on="vertices", show=False)
        if st.t1 is not None:
            kv.add_scalar_quantity("surface", "angle(t1,t2)", sc._frame_angle_deg(st.t1, st.t2),
                                   defined_on="vertices", show=False)
        if s["show_centre_surface"] and st.r_uv is not None:
            Vc, Fc = sc.sphere_center_surface(st)
            kv.register_surface_mesh("sphere centres S + r n", Vc, Fc, color=(0.6, 0.02, 0.8),
                                     opacity=0.4, show=False)
            kv.add_scalar_quantity("sphere centres S + r n", "r", sc.radius_grid(st),
                                   defined_on="vertices", show=False)
        if s["show_cross"] and st.t1 is not None:
            P = st.bspline(st.u_pts, st.v_pts).reshape(-1, 3)
            e = np.mean(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1))
            kv.register_curve_network("t1", *sc.cross_segments(P, st.t1, 1.2 * e),
                                      radius=0, color=(0.9, 0.2, 0.1))
            kv.register_curve_network("t2 (S-conjugate)", *sc.cross_segments(P, st.t2, 1.2 * e),
                                      radius=0, color=(0.1, 0.3, 0.9))
        if st.V_remesh is not None:
            kv.register_surface_mesh("Q (quad mesh)", st.V_remesh, st.F_remesh,
                                     color=(0.9, 0.8, 0.1), show_edges=True)
        if self.init_spheres is not None:
            width = np.ptp(st.V_remesh[:, 0])
            shift = np.array([1.2 * width, 0.0, 0.0]) if s["side_by_side"] else np.zeros(3)
            A0, B0, C0 = self.init_spheres
            self.draw_sphere_mesh("init", st.V_remesh, A0, B0, C0, np.zeros(3),
                                  (0.75, 0.75, 0.75))
            if st.postopt is not None:
                A, B, C = st.postopt.unpack("A", "B", "C")
                V_opt = sc.postopt_vertices(st)
                self.draw_sphere_mesh("optimised", V_opt, A, B, C, shift, (0.85, 0.75, 0.4))
                if s["side_by_side"]:
                    kv.register_surface_mesh("Q (quad mesh), shifted", V_opt + shift,
                                             st.F_remesh, color=(0.9, 0.8, 0.1),
                                             show_edges=True, show=False)

    # ── panel ────────────────────────────────────────────────────────────────

    def gui(self):
        s = self.s
        redraw = False
        try:
            with kv.imgui.header("Surface"):
                changed = kv.imgui.dropdown("B-spline", s, "surface", self.names)[0]
                k = self.names.index(s["surface"])
                if kv.imgui.button("Prev"):
                    s["surface"] = self.names[(k - 1) % len(self.names)]
                    changed = True
                if kv.imgui.button("Next"):
                    s["surface"] = self.names[(k + 1) % len(self.names)]
                    changed = True
                if changed:
                    self.load()
                    self.refit = True      # the viewer keeps its camera across kv.clear()
                    redraw = True
                if kv.imgui.button("Flip normals"):
                    sc.flip_normals(self.st)
                    self.update_congruence()
                    redraw = True
                if kv.imgui.button("Swap u/v"):
                    sc.swap_uv(self.st)
                    s["u0"], s["u1"] = self.st.interval_u
                    s["v0"], s["v1"] = self.st.interval_v
                    s["nu"], s["nv"] = self.st.u_sample_num, self.st.v_sample_num
                    self.update_congruence()
                    redraw = True
            with kv.imgui.header("Sampling"):
                ch = False
                for key, label in (("u0", "u start"), ("u1", "u end"),
                                   ("v0", "v start"), ("v1", "v end")):
                    ch |= kv.imgui.slider_float(label, s, key, 0.0, 1.0, 0.01)[0]
                ch |= kv.imgui.slider_int("u samples", s, "nu", 5, 100, 1)[0]
                ch |= kv.imgui.slider_int("v samples", s, "nv", 5, 100, 1)[0]
                if ch:
                    s["u0"], s["u1"] = sorted((s["u0"], s["u1"]))
                    s["v0"], s["v1"] = sorted((s["v0"], s["v1"]))
                    self.update_sampling()
                    redraw = True
            with kv.imgui.header("Spheres r = lambda / H"):
                if kv.imgui.slider_float("lambda", s, "lam", 0.0, 2.0, 0.05)[0]:
                    self.update_congruence()
                    redraw = True
            with kv.imgui.header("Directions (principal frame)"):
                ch = kv.imgui.dropdown("method", s, "method", METHODS)[0]
                ch |= kv.imgui.slider_float("theta (deg)", s, "theta", 0.0, 90.0, 1.0)[0]
                ch |= kv.imgui.slider_float("theta start (deg)", s, "theta0", 0.0, 90.0, 1.0)[0]
                ch |= kv.imgui.slider_float("theta end (deg)", s, "theta1", 0.0, 90.0, 1.0)[0]
                if ch:
                    self.update_congruence()
                    redraw = True
            with kv.imgui.header("Remesh"):
                kv.imgui.slider_float("gradient", s, "gradient", 5.0, 300.0, 5.0)
                if kv.imgui.button("gradient -5"):
                    s["gradient"] = max(5.0, float(s["gradient"]) - 5.0)
                if kv.imgui.button("gradient +5"):
                    s["gradient"] = min(300.0, float(s["gradient"]) + 5.0)
                kv.imgui.slider_float("constraints", s, "constraints", 0.0, 1.0, 0.05)
                if kv.imgui.button("Remesh"):
                    print(f"[sconj] remeshing: gradient {s['gradient']:g}, constraints "
                          f"{s['constraints']:g}", flush=True)
                    self.remesh()
                    redraw = True
            with kv.imgui.header("Projection"):
                if kv.imgui.button("Project onto the surface"):
                    self.project()
                    redraw = True
            with kv.imgui.header("Sphere mesh"):
                kv.imgui.checkbox("fix the quad mesh (spheres only)", s, "fix_mesh")
                kv.imgui.slider_int("iterations", s, "iters", 10, 500, 10)
                redraw |= kv.imgui.dropdown("panels", s, "panel_method", PANEL_METHODS)[0]
                redraw |= kv.imgui.checkbox("init | optimised side by side", s, "side_by_side")[0]
                if kv.imgui.button("Initialise and optimise"):
                    self.spheres()
                    redraw = True
            with kv.imgui.header("Show"):
                redraw |= kv.imgui.checkbox("cross field t1 / t2", s, "show_cross")[0]
                redraw |= kv.imgui.checkbox("centre surface S + r n", s, "show_centre_surface")[0]
            with kv.imgui.header("Save"):
                if kv.imgui.button("Save"):
                    sc.save_sconj_results(self.st)
        except Exception:
            traceback.print_exc()
        if redraw:
            self.render()
            if self.refit:
                # after the callback's geometry has reached the viewer
                threading.Timer(0.5, kv.reset_camera).start()
                self.refit = False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--surface", default=None, help="B-spline to start with")
    args = ap.parse_args()
    app = SConjGUI(args.surface)
    kv.init()
    kv.set_user_callback(app.gui, app_name="sconjugacy", on_load=app.render)
    kv.show()


if __name__ == "__main__":
    main()
