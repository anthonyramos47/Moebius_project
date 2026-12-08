"""
Angle optimisation and a Möbius transformation on the circular quad mesh
data/qmeshes/torus_inverted_gui_circular.obj.

1. Two optimisations with the paper's weights, no E_reg, adaptive LM damping
   and 200 iterations (run to convergence), starting from the discrete central spheres of the
   circular mesh (paper Sec. 6.1, Lemma 6.1):
   target intersection angle 0 (smooth spheres) and pi/3 = 60 deg (Fig. 10).
2. A Möbius transformation — the inversion x -> o + rho^2 (x - o)/|x - o|^2 —
   applied to the input mesh and to the optimised spheres of each run.
3. On the transformed mesh, the transformed mesh and spheres are the
   initialisation of the same optimisation (same energies and target angle).
   The angle term is needed: fitting the faces alone has no unique minimum on
   a circular mesh, and the spheres drift along their pencils.

Exports to output/scripts/sqmesh/torus_inverted_gui_circular/<run>/, in the
input units, with run = angle0, angle60, moebius_angle0, moebius_angle60:
sphere_panels.obj, panel_boundaries.obj, spheres.dat, mesh.obj
(see moebius.striangle.export_results); the inversion is in moebius.txt.

    python scripts/torus_moebius.py
"""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for sub in ("hanan/src", "kayviz/src"):
    sys.path.insert(0, str(ROOT / "Chakana_Geo" / sub))

import moebius.striangle as stri  # noqa: E402

MESH = "torus_inverted_gui_circular"
MESH_DIR = stri.QMESH_DIR
OUT_DIR = stri.SQMESH_DIR      # output/scripts/sqmesh/<mesh>/<run>/
BOX = 4.0
ANGLES_DEG = (0.0, 60.0)    # smooth spheres, and pi/3 as in the paper's Fig. 10
MAX_ITER = 200      # with adaptive damping: converged (60 was not)
WEIGHTS = dict(w_sphere=1.0, w_unit=100.0, w_angle=0.01, w_reg=0.0,   # paper, w = lambda^2
               adaptive_mu=True)
# Step 6 keeps the angle term: fitting the faces alone has no unique minimum on
# a circular mesh (every sphere through a face's circle fits it), so without
# it the spheres drift along their pencils.
FIT_ANGLE = WEIGHTS
PANEL_METHOD = "bisector"
PANEL_TRIANGLES = 30

# Inversion, in the input units: centre at 0.9 bounding-box diagonals from the
# box centre along a generic direction (outside the mesh), radius one diagonal.
INV_DIRECTION = np.array([1.0, 0.6, 1.2])
INV_DISTANCE = 0.9     # bounding-box diagonals
INV_RADIUS = 1.0       # bounding-box diagonals


def angle_stats(st, A=None, B=None, C=None):
    a = stri.intersection_angles(st, A, B, C)
    ok = np.isfinite(a)
    return f"mean {a[ok].mean():.2f}°, max {a[ok].max():.2f}°, {(~ok).sum()} without a real circle"


def main() -> None:
    # ── 1. angle 0 and 45 deg ────────────────────────────────────────────────
    results = {}
    for alpha in ANGLES_DEG:
        tag = f"angle{alpha:g}"
        print(f"{'=' * 78}\n{MESH}: {tag}\n{'=' * 78}")
        st = stri.load_trimesh(MESH, tag, mesh_dir=MESH_DIR, out_dir=OUT_DIR, box=BOX)
        stri.init_spheres(st, fit="central")
        stri.setup_optimizer(st, alpha_deg=alpha, **WEIGHTS)
        stri.run_optimizer(st, max_iter=MAX_ITER)
        print()
        stri.report(st, "init:      ", st.A0, st.B0, st.C0)
        stri.report(st, "optimised: ")
        stri.export_results(st, PANEL_METHOD, PANEL_TRIANGLES)
        results[tag] = (st, stri.unscaled_spheres(st))

    # ── 2. Möbius transformation of the mesh and the spheres ─────────────────
    st0 = results[f"angle{ANGLES_DEG[0]:g}"][0]
    V_in = st0.V / st0.scale + st0.offset
    lo, hi = V_in.min(axis=0), V_in.max(axis=0)
    diag = np.linalg.norm(hi - lo)
    o = 0.5 * (lo + hi) + INV_DISTANCE * diag * INV_DIRECTION / np.linalg.norm(INV_DIRECTION)
    rho = INV_RADIUS * diag
    d_min = np.linalg.norm(V_in - o, axis=1).min()
    V_m = stri.moebius_inversion(V_in, o, rho)
    mesh_root = os.path.dirname(st0.save_path)
    with open(os.path.join(mesh_root, "moebius.txt"), "w") as fh:
        fh.write("inversion x -> o + rho^2 (x - o) / |x - o|^2, input units\n")
        fh.write(f"o {o[0]:.12g} {o[1]:.12g} {o[2]:.12g}\nrho {rho:.12g}\n")
    L_in = np.linalg.norm(V_in[st0.e_u] - V_in[st0.e_w], axis=1)
    L_m = np.linalg.norm(V_m[st0.e_u] - V_m[st0.e_w], axis=1)
    print(f"\nMöbius: inversion centre {np.round(o, 3)}, radius {rho:.3f} "
          f"(nearest vertex at {d_min / diag:.2f} diagonals); "
          f"edge-length ratio after/before from {(L_m / L_in).min():.2f} to {(L_m / L_in).max():.2f}\n")

    # ── 3. fit only, on the transformed mesh ─────────────────────────────────
    for tag, (st, (A, B, C)) in results.items():
        mtag = f"moebius_{tag}"
        print(f"{'=' * 78}\n{MESH}: {mtag}\n{'=' * 78}")
        stm = stri.state_from_mesh(MESH, V_m, st.F, mtag, out_dir=OUT_DIR, box=BOX)
        stm.A0, stm.B0, stm.C0 = stri.scaled_spheres(stm, *stri.invert_spheres(A, B, C, o, rho))
        stri.setup_optimizer(stm, alpha_deg=float(tag[len("angle"):]), **FIT_ANGLE)
        stri.run_optimizer(stm, max_iter=MAX_ITER)
        print()
        print(f"angles before the transformation: {angle_stats(st)}")
        stri.report(stm, "transformed: ", stm.A0, stm.B0, stm.C0)
        stri.report(stm, "fitted:      ")
        stri.export_results(stm, PANEL_METHOD, PANEL_TRIANGLES)


if __name__ == "__main__":
    main()
